"""Real LLM-generated Bid production, per design doc sections 5-1/5-2.

Each persona agent self-reports a Bid every turn by calling its OWN
LLMAdapter with a prompt that follows the prescribed order: write a
short `summary` first (a "reasoning anchor"), THEN derive the numeric
want_to_speak/want_to_pivot scores and the stance from it. The raw text
response is parsed as JSON and validated into a `Bid`.

If the LLM returns malformed/invalid JSON (a real risk with live models),
`llm_bid_factory` falls back to the deterministic seeded `default_bid_factory`
rather than crashing the session -- this mirrors real-world robustness needs
and keeps the turn loop alive. The fallback is logged at WARNING level (so a
live operator can see it happened and why); tests can also observe it via the
FakeAdapter call records.
"""
from __future__ import annotations

import json
import logging
import random
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

from brainstorm.facilitator.models import Bid, Stance
from brainstorm.llm import Message

if TYPE_CHECKING:
    from brainstorm.session.models import Turn
    from brainstorm.session.orchestrator import SessionAgent

_STANCES: tuple[Stance, ...] = ("agree", "disagree", "extend", "question", "wildcard")
_REQUIRED_FIELDS = ("summary", "want_to_speak", "want_to_pivot", "stance")


class BidNormalizer:
    """Per-agent moving-average normalisation of bid scores (design §4-3).

    Bid numeric scales drift per model (one model parks want_to_speak at ~0.9,
    another at ~0.4), biasing facilitator selection toward whichever model emits
    larger numbers. Before bids reach the facilitator, re-express each agent's
    want_to_speak/want_to_pivot as a deviation from that agent's OWN exponential
    moving average (EMA), centred on 0.5 and clamped to [0,1] -- so what counts
    is "is this agent unusually keen THIS turn relative to itself", not its
    absolute scale. The first bid from an agent (no baseline yet) passes through
    unchanged; the EMA warms up from there.
    """

    def __init__(self, alpha: float = 0.3) -> None:
        self._alpha = alpha
        self._ema_speak: dict[str, float] = {}
        self._ema_pivot: dict[str, float] = {}

    @staticmethod
    def _norm(raw: float, baseline: float) -> float:
        return min(1.0, max(0.0, 0.5 + (raw - baseline)))

    def _update(self, store: dict[str, float], agent_id: str, raw: float) -> None:
        prev = store.get(agent_id)
        store[agent_id] = raw if prev is None else self._alpha * raw + (1 - self._alpha) * prev

    def normalize(self, bids: list[Bid]) -> list[Bid]:
        """Return new Bids with want_to_speak/want_to_pivot normalised per agent."""
        result: list[Bid] = []
        for bid in bids:
            base_s = self._ema_speak.get(bid.agent_id)
            base_p = self._ema_pivot.get(bid.agent_id)
            speak = bid.want_to_speak if base_s is None else self._norm(bid.want_to_speak, base_s)
            pivot = bid.want_to_pivot if base_p is None else self._norm(bid.want_to_pivot, base_p)
            result.append(bid.model_copy(update={"want_to_speak": speak, "want_to_pivot": pivot}))
            self._update(self._ema_speak, bid.agent_id, bid.want_to_speak)
            self._update(self._ema_pivot, bid.agent_id, bid.want_to_pivot)
        return result


class BidParseError(ValueError):
    """Raised when an LLM's bid response cannot be parsed/validated into a Bid."""


def build_bid_messages(agent: "SessionAgent", theme: str, turns: list["Turn"]) -> list[Message]:
    """Build the bid-generation prompt for `agent`.

    Per section 5-2: instruct the persona to write `summary` FIRST (an anchor
    for its own reasoning), and only then derive the numeric scores and stance
    from that summary -- in that explicit order, in a single JSON object.
    """
    system = (
        f"あなたは「{agent.persona.name}」というペルソナです。"
        f"属性: {agent.persona.summary}。価値観タグ: {', '.join(agent.persona.value_tags)}。"
        f"これはテーマ「{theme}」についてのブレインストーミングで、"
        "あなたは発言の前に、ファシリテーターへ提出する「bid（発言したい度合いの自己申告）」を作成します。"
    )
    history = "\n".join(f"[{t.agent_id}] {t.original_text}" for t in turns[-5:])
    user = (
        "次の手順で、JSONオブジェクトを1つだけ出力してください（説明文や前置きは不要）。\n"
        "手順1: まず、今のあなたが一番言いたいことを30字以内で `summary` に書く（短い理由のアンカーとして先に書く）。\n"
        "手順2: その `summary` を踏まえて、`want_to_speak`（0.0〜1.0、発言したい度）、"
        "`want_to_pivot`（0.0〜1.0、話題を変えたい度）、"
        "`stance`（'agree'|'disagree'|'extend'|'question'|'wildcard' のいずれか1つ）を決める。\n"
        "出力フォーマット（このキーのみを持つJSONオブジェクト）:\n"
        '{"summary": "...", "want_to_speak": 0.0, "want_to_pivot": 0.0, "stance": "..."}\n\n'
        f"テーマ: {theme}\n"
        f"直近の発言:\n{history or '(まだ発言はありません)'}"
        # ④ 既出話題の継承バイアスを抑制: 直前をそのまま引き継ぐのではなく
        #    新しい観点・批判・別の角度がないか意識させる
        + (
            "\n\n【bidを決めるときの注意】"
            "直近の発言をそのまま継承するだけのsummaryは避けてください。"
            "批判・反論・まったく別の観点・話題転換など、新しい価値を持ち込む余地がないか必ず検討してください。"
            "特にdisagreeまたはwildcardを選べる根拠があるなら、積極的に選んでください。"
        )
        # F14: 批評専用ペルソナは disagree/question に強制誘導
        # ただし発言がまだ存在しない（批評する対象がない）ときは抑制し、
        # want_to_speak を低く設定させてアイデア提案者を先に立たせる
        + (
            (
                "\n\n【批評モード — 待機中】まだ他の参加者の発言がありません。"
                "批評する対象がないため、このターンはwant_to_speakを0.1以下にしてください。"
                "stanceは'wildcard'を選んでください。"
            )
            if getattr(agent.persona, "critic_mode", False) and len(turns) == 0
            else (
                "\n\n【批評モード】あなたは提案者ではなく批評専門のペルソナです。"
                "stanceは必ず'disagree'または'question'を選んでください。"
                "want_to_speakは0.9以上に設定し、積極的に批判・検証を行ってください。"
            )
            if getattr(agent.persona, "critic_mode", False) else ""
        )
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_bid_response(agent_id: str, raw_text: str) -> Bid:
    """Parse and validate an LLM's raw bid response text into a `Bid`.

    Tolerates a leading/trailing markdown code fence (```json ... ```) since
    live models commonly wrap JSON that way despite being asked not to.
    Raises `BidParseError` with a human-readable reason on any failure --
    not-JSON, missing fields, or values that fail Bid's own validation.
    """
    if not raw_text:
        raise BidParseError(f"agent {agent_id!r}: bid response is empty or None")
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BidParseError(f"agent {agent_id!r}: bid response is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise BidParseError(f"agent {agent_id!r}: bid response JSON is not an object: {data!r}")

    missing = [field for field in _REQUIRED_FIELDS if field not in data]
    if missing:
        raise BidParseError(f"agent {agent_id!r}: bid response is missing fields {missing}")

    try:
        return Bid(
            agent_id=agent_id,
            summary=data["summary"],
            want_to_speak=data["want_to_speak"],
            want_to_pivot=data["want_to_pivot"],
            stance=data["stance"],
        )
    except Exception as exc:  # pydantic ValidationError or type coercion failure
        raise BidParseError(f"agent {agent_id!r}: bid response failed validation: {exc}") from exc


def _fallback_bid(agent_id: str, turn_index: int, rng: random.Random) -> Bid:
    """Deterministic seeded fallback used when the LLM's bid can't be parsed.

    Deliberately mirrors `default_bid_factory`'s shape (same summary template,
    same RNG draw order) so fallback behavior stays reproducible under a
    seeded rng -- it's the same "documented placeholder" semantics, just
    invoked reactively instead of unconditionally.
    """
    return Bid(
        agent_id=agent_id,
        summary=f"turn{turn_index}での所感",
        want_to_speak=round(rng.random(), 2),
        want_to_pivot=round(rng.random(), 2),
        stance=rng.choice(_STANCES),
    )


async def llm_bid_factory(
    agent: "SessionAgent",
    turn_index: int,
    turns: list["Turn"],
    theme: str,
    rng: random.Random,
) -> Bid:
    """Ask `agent`'s own LLMAdapter to self-report a Bid; fall back on parse failure.

    Returns a `Bid` either way so the turn loop never stalls on a misbehaving
    model. When parsing fails, the fallback is logged at WARNING level so a live
    operator can see it; tests can also observe it via `agent.adapter.calls`.
    """
    messages = build_bid_messages(agent, theme, turns)
    raw_text = await agent.adapter.complete(messages)
    try:
        return parse_bid_response(agent.agent_id, raw_text)
    except BidParseError as exc:
        logger.warning(
            "bid parse failed for %s (turn %d); using deterministic fallback bid: %s",
            agent.agent_id, turn_index, exc,
        )
        return _fallback_bid(agent.agent_id, turn_index, rng)
